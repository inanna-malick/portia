"""Memory-mapped lazy `NVFP4` / `MXFP8` routed-expert execution (`MmapLazyCompressedExperts`)
for running `26.4B` `Inkling-2-Mini` checkpoints on `< 48 GiB` VRAM workstations (`Seam 2.3`).

Upstream `transformers`'s `Inkling2LoopDequantizeExperts` eagerly expands all `24 * 128` routed
experts into `49.1 GiB` of dense `BF16` at checkpoint load time. `MmapLazyCompressedExperts`
keeps the `14.59 GiB` compressed `.safetensors` shards zero-copy memory-mapped in the OS page
cache (`safe_open(..., device="cpu")`), skips eager expert allocation during `from_pretrained`,
maintains a bounded GPU LRU cache (`PORTIA_EXPERT_GPU_CACHE_MB`), and dequantizes + interleaves
only the active routed experts (`<= 8` per decode token) on GPU with `0.0` `BF16` bit-drift
relative to `Inkling2LoopDequantizeExperts` + `Interleave(dim=1)`.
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

_LAZY_LOAD_LOCK = threading.Lock()

E2M1_VALUES: tuple[float, ...] = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

_EXPERT_SHARD_KEY_RE = re.compile(
    r"^(?:model\.(?:llm|language_model)\.|model\.)?layers\.(\d+)\.mlp\.experts\."
    r"(w13_weight|w13_weight_scale|w13_weight_amax|w13_weight_outer_scale_denominator|"
    r"w2_weight|w2_weight_scale|w2_weight_amax|w2_weight_outer_scale_denominator|"
    r"gate_up_proj|down_proj)$"
)

_VRAM_EAGER_THRESHOLD_BYTES: int = 48 * (1024**3)
_DEFAULT_GPU_CACHE_MAX_MB: int = 8192
_DEFAULT_CPU_CACHE_MAX_MB: int = 512
_BMM_TOKEN_CHUNK: int = 16


def _cuda_sm_major_for_dev(dev: torch.device) -> int:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 0
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    major, _ = torch.cuda.get_device_capability(idx)
    return int(major)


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
    return any(
        "w13_weight" in fields and "w13_weight_scale" in fields
        for fields in by_layer.values()
    )


def should_enable_lazy_experts(
    checkpoint_dir: Path | str,
    *,
    device: str | torch.device,
) -> bool:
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
    if dev.type != "cuda" or not torch.cuda.is_available():
        return False
    if not has_compressed_expert_shards(by_layer):
        return False

    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    total_mem = int(torch.cuda.get_device_properties(idx).total_memory)
    return total_mem < _VRAM_EAGER_THRESHOLD_BYTES


def resolve_lazy_expert_cache_bytes(
    device: str | torch.device,
    *,
    cache_mb_override: float | None = None,
) -> int:
    """Resolve bounded LRU byte budget (`PORTIA_EXPERT_GPU_CACHE_MB` or VRAM-aware default)."""
    if cache_mb_override is not None:
        return max(0, int(float(cache_mb_override) * 1024 * 1024))
    env_mb = os.environ.get("PORTIA_EXPERT_GPU_CACHE_MB", "").strip()
    if env_mb:
        return max(0, int(float(env_mb) * 1024 * 1024))

    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        total_vram = int(torch.cuda.get_device_properties(idx).total_memory)
        headroom = total_vram - int(4.2 * (1024**3))
        if headroom <= 0:
            return 0
        return min(_DEFAULT_GPU_CACHE_MAX_MB * 1024 * 1024, int(headroom * 0.75))
    return _DEFAULT_CPU_CACHE_MAX_MB * 1024 * 1024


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

    def put(self, layer_idx: int, expert_idx: int, gate_up: torch.Tensor, down: torch.Tensor) -> None:
        key = (int(layer_idx), int(expert_idx))
        old = self._entries.pop(key, None)
        if old is not None:
            self.used_bytes -= old[2]

        gu_logical_bytes = int(gate_up.numel() * gate_up.element_size())
        dn_logical_bytes = int(down.numel() * down.element_size())
        if self.max_bytes <= 0 or (gu_logical_bytes + dn_logical_bytes) > self.max_bytes:
            return

        gate_up_unaliased = (
            gate_up.detach().clone()
            if int(gate_up.untyped_storage().nbytes()) > gu_logical_bytes or not gate_up.is_contiguous()
            else gate_up.detach()
        )
        down_unaliased = (
            down.detach().clone()
            if int(down.untyped_storage().nbytes()) > dn_logical_bytes or not down.is_contiguous()
            else down.detach()
        )
        if (
            gu_logical_bytes > 0
            and gate_up_unaliased.untyped_storage().data_ptr() == down_unaliased.untyped_storage().data_ptr()
        ):
            down_unaliased = down_unaliased.clone()

        entry_bytes = int(
            gate_up_unaliased.untyped_storage().nbytes() + down_unaliased.untyped_storage().nbytes()
        )
        if entry_bytes > self.max_bytes:
            return

        while self._entries and self.used_bytes + entry_bytes > self.max_bytes:
            _, (_, _, evicted_bytes) = self._entries.popitem(last=False)
            self.used_bytes -= evicted_bytes
            self.evictions += 1

        self._entries[key] = (gate_up_unaliased, down_unaliased, entry_bytes)
        self.used_bytes += entry_bytes

    def invalidate(self, layer_idx: int, expert_idx: int) -> None:
        key = (int(layer_idx), int(expert_idx))
        old = self._entries.pop(key, None)
        if old is not None:
            self.used_bytes -= old[2]

    def clear(self) -> None:
        self._entries.clear()
        self.used_bytes = 0


class MmapShardHandlePool:
    """Holds zero-copy CPU `safe_open` mmap handles and cached slice views across layers."""

    def __init__(self) -> None:
        self._handles: dict[Path, Any] = {}
        self._slices: dict[tuple[Path, str], Any] = {}

    def get_slice(self, shard_path: Path, key: str) -> Any:
        resolved = shard_path.resolve()
        ckey = (resolved, key)
        sl = self._slices.get(ckey)
        if sl is not None:
            return sl
        handle = self._handles.get(resolved)
        if handle is None:
            handle = safe_open(str(resolved), framework="pt", device="cpu")
            self._handles[resolved] = handle
        sl = handle.get_slice(key)
        self._slices[ckey] = sl
        return sl

    def get_tensor(self, shard_path: Path, key: str) -> torch.Tensor:
        resolved = shard_path.resolve()
        handle = self._handles.get(resolved)
        if handle is None:
            handle = safe_open(str(resolved), framework="pt", device="cpu")
            self._handles[resolved] = handle
        return handle.get_tensor(key)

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


class MmapLazyCompressedExperts(nn.Module):
    """On-demand GPU dequantizing expert bank backed by zero-copy `.safetensors` mmap slices."""

    _is_portia_lazy_experts: bool = True

    def __init__(
        self,
        *,
        layer_idx: int,
        orig_experts: nn.Module,
        layer_fields: dict[str, tuple[Path, str]],
        shard_pool: MmapShardHandlePool,
        lru_cache: LazyExpertLruCache,
        target_device: str | torch.device,
        target_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.num_experts = int(orig_experts.num_experts)
        self.hidden_dim = int(orig_experts.hidden_dim)
        self.intermediate_dim = int(orig_experts.intermediate_dim)
        self.act_fn = orig_experts.act_fn
        self._orig_apply_gate = orig_experts._apply_gate
        self._shard_pool = shard_pool
        self._cache = lru_cache
        self.target_device = torch.device(target_device)
        self.target_dtype = target_dtype

        self._gate_up_overlays: dict[int, torch.Tensor] = {}
        self._down_overlays: dict[int, torch.Tensor] = {}

        if "w13_weight" in layer_fields and "w13_weight_scale" in layer_fields:
            self._w13_slice = shard_pool.get_slice(*layer_fields["w13_weight"])
            self._w13_scale_slice = shard_pool.get_slice(*layer_fields["w13_weight_scale"])
            self._w2_slice = shard_pool.get_slice(*layer_fields["w2_weight"])
            self._w2_scale_slice = shard_pool.get_slice(*layer_fields["w2_weight_scale"])
            self._w13_needs_interleave = True

            if "w13_weight_amax" in layer_fields:
                self.compression_format = "nvfp4"
                self._raw_w13_amax = shard_pool.get_tensor(*layer_fields["w13_weight_amax"]).detach().cpu()
                self._raw_w13_denom = shard_pool.get_tensor(*layer_fields["w13_weight_outer_scale_denominator"]).detach().cpu()
                self._raw_w2_amax = shard_pool.get_tensor(*layer_fields["w2_weight_amax"]).detach().cpu()
                self._raw_w2_denom = shard_pool.get_tensor(*layer_fields["w2_weight_outer_scale_denominator"]).detach().cpu()
            else:
                self.compression_format = "mxfp8"
                self._raw_w13_amax = None
                self._raw_w13_denom = None
                self._raw_w2_amax = None
                self._raw_w2_denom = None
        else:
            self.compression_format = "dense"
            if "gate_up_proj" in layer_fields:
                self._w13_slice = shard_pool.get_slice(*layer_fields["gate_up_proj"])
                self._w13_needs_interleave = False
            elif "w13_weight" in layer_fields:
                self._w13_slice = shard_pool.get_slice(*layer_fields["w13_weight"])
                self._w13_needs_interleave = True
            else:
                raise KeyError(f"Layer {layer_idx} missing w13_weight / gate_up_proj in safetensors index")

            if "down_proj" in layer_fields:
                self._w2_slice = shard_pool.get_slice(*layer_fields["down_proj"])
            elif "w2_weight" in layer_fields:
                self._w2_slice = shard_pool.get_slice(*layer_fields["w2_weight"])
            else:
                raise KeyError(f"Layer {layer_idx} missing w2_weight / down_proj in safetensors index")

            self._w13_scale_slice = None
            self._w2_scale_slice = None
            self._raw_w13_amax = None
            self._raw_w13_denom = None
            self._raw_w2_amax = None
            self._raw_w2_denom = None

        self._e2m1_byte_lut: torch.Tensor | None = None
        self._w13_factor: torch.Tensor | None = None
        self._w2_factor: torch.Tensor | None = None
        self._rebuild_device_tables()

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        return self._orig_apply_gate(gate_up)

    def _rebuild_device_tables(self) -> None:
        dev = self.target_device
        dt = self.target_dtype
        if self.compression_format == "nvfp4":
            e2m1_vals = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=dev)
            byte = torch.arange(256, device=dev)
            self._e2m1_byte_lut = torch.stack((e2m1_vals[byte & 0xF], e2m1_vals[byte >> 4]), dim=-1)
            assert self._raw_w13_amax is not None and self._raw_w13_denom is not None
            assert self._raw_w2_amax is not None and self._raw_w2_denom is not None
            # Match upstream `transformers` loader behavior where float32 amax/denominator are cast
            # to parameter `dtype` prior to `Inkling2LoopDequantizeExperts.convert` (`max_abs_diff == 0.0`).
            self._w13_factor = (
                self._raw_w13_amax.to(device=dev, dtype=dt).float()
                / self._raw_w13_denom.to(device=dev, dtype=dt).float()
            )
            self._w2_factor = (
                self._raw_w2_amax.to(device=dev, dtype=dt).float()
                / self._raw_w2_denom.to(device=dev, dtype=dt).float()
            )
        else:
            self._e2m1_byte_lut = None
            self._w13_factor = None
            self._w2_factor = None

    def sync_device_and_dtype(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> None:
        new_dev = torch.device(device) if device is not None else self.target_device
        new_dt = dtype if dtype is not None else self.target_dtype
        if new_dev == self.target_device and new_dt == self.target_dtype:
            return
        self.target_device = new_dev
        self.target_dtype = new_dt
        self._rebuild_device_tables()
        for k, v in list(self._gate_up_overlays.items()):
            self._gate_up_overlays[k] = v.to(device=new_dev, dtype=new_dt).contiguous()
        for k, v in list(self._down_overlays.items()):
            self._down_overlays[k] = v.to(device=new_dev, dtype=new_dt).contiguous()
        self._cache.clear()

    def _dequantize_proj_batch(
        self,
        expert_ids: list[int],
        *,
        is_down: bool,
        device: torch.device,
    ) -> torch.Tensor:
        if device != self.target_device:
            self.sync_device_and_dtype(device=device)
        if device.type == "cuda" and len(expert_ids) > 16:
            return torch.cat(
                [
                    self._dequantize_proj_batch(expert_ids[i : i + 16], is_down=is_down, device=device)
                    for i in range(0, len(expert_ids), 16)
                ],
                dim=0,
            )
        dt = self.target_dtype
        m = len(expert_ids)
        w_slice = self._w2_slice if is_down else self._w13_slice
        w_cpu = torch.stack([w_slice[e] for e in expert_ids], dim=0)

        if self.compression_format == "dense":
            out = w_cpu.to(device=device, dtype=dt, non_blocking=(device.type == "cuda"))
            if not is_down and self._w13_needs_interleave:
                out = _deinterleave_w13_dim1(out)
            return out.contiguous()

        s_slice = self._w2_scale_slice if is_down else self._w13_scale_slice
        assert s_slice is not None
        s_cpu = torch.stack([s_slice[e] for e in expert_ids], dim=0)
        non_block = device.type == "cuda"
        w_dev = w_cpu.to(device=device, non_blocking=non_block)
        s_dev = s_cpu.to(device=device, non_blocking=non_block)
        rows = int(w_dev.shape[1])

        if self.compression_format == "mxfp8":
            cols = int(w_dev.shape[2])
            block_scale = s_dev.to(dt).float()
            vals = w_dev.to(dt).float().view(*block_scale.shape, 32)
            vals = vals * torch.exp2(block_scale - 127)[..., None]
            out = vals.reshape(m, rows, cols).to(dt)
        else:
            assert self._e2m1_byte_lut is not None
            cols = int(w_dev.shape[2]) * 2
            factor_full = self._w2_factor if is_down else self._w13_factor
            assert factor_full is not None
            idx_t = torch.tensor(expert_ids, dtype=torch.long, device=device)
            factor_sub = factor_full.index_select(0, idx_t)
            codes = w_dev.to(torch.uint8).long()
            block_scale = s_dev.to(dt).float()
            vals = self._e2m1_byte_lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
            vals = vals * factor_sub[:, None, None, None]
            out = vals.reshape(m, rows, cols).to(dt)

        if not is_down and self._w13_needs_interleave:
            out = _deinterleave_w13_dim1(out)
        return out.contiguous()

    def get_expert_gate_up(self, expert_idx: int, *, include_overlay: bool = True) -> torch.Tensor:
        e = int(expert_idx)
        if not 0 <= e < self.num_experts:
            raise IndexError(f"expert_idx {e} out of bounds 0..{self.num_experts}")
        if include_overlay and e in self._gate_up_overlays:
            return self._gate_up_overlays[e]
        cached = self._cache.get(self.layer_idx, e)
        if cached is not None:
            return cached[0]
        return self._dequantize_proj_batch([e], is_down=False, device=self.target_device)[0]

    def get_expert_down(self, expert_idx: int, *, include_overlay: bool = True) -> torch.Tensor:
        e = int(expert_idx)
        if not 0 <= e < self.num_experts:
            raise IndexError(f"expert_idx {e} out of bounds 0..{self.num_experts}")
        if include_overlay and e in self._down_overlays:
            return self._down_overlays[e]
        cached = self._cache.get(self.layer_idx, e)
        if cached is not None:
            return cached[1]
        return self._dequantize_proj_batch([e], is_down=True, device=self.target_device)[0]

    def get_expert_gate_up_overlay(self, expert_idx: int) -> torch.Tensor | None:
        return self._gate_up_overlays.get(int(expert_idx))

    def get_expert_down_overlay(self, expert_idx: int) -> torch.Tensor | None:
        return self._down_overlays.get(int(expert_idx))

    def set_expert_gate_up_overlay(self, expert_idx: int, weight_2d: torch.Tensor | None) -> None:
        e = int(expert_idx)
        if not 0 <= e < self.num_experts:
            raise IndexError(f"expert_idx {e} out of bounds 0..{self.num_experts}")
        self._cache.invalidate(self.layer_idx, e)
        if weight_2d is None:
            self._gate_up_overlays.pop(e, None)
            return
        expected = (2 * self.intermediate_dim, self.hidden_dim)
        if tuple(int(x) for x in weight_2d.shape) != expected:
            raise ValueError(f"gate_up overlay shape {tuple(weight_2d.shape)} != expected {expected}")
        self._gate_up_overlays[e] = weight_2d.detach().to(
            device=self.target_device, dtype=self.target_dtype
        ).contiguous()

    def set_expert_down_overlay(self, expert_idx: int, weight_2d: torch.Tensor | None) -> None:
        e = int(expert_idx)
        if not 0 <= e < self.num_experts:
            raise IndexError(f"expert_idx {e} out of bounds 0..{self.num_experts}")
        self._cache.invalidate(self.layer_idx, e)
        if weight_2d is None:
            self._down_overlays.pop(e, None)
            return
        expected = (self.hidden_dim, self.intermediate_dim)
        if tuple(int(x) for x in weight_2d.shape) != expected:
            raise ValueError(f"down overlay shape {tuple(weight_2d.shape)} != expected {expected}")
        self._down_overlays[e] = weight_2d.detach().to(
            device=self.target_device, dtype=self.target_dtype
        ).contiguous()

    def clear_overlays(self) -> None:
        for e in set(self._gate_up_overlays) | set(self._down_overlays):
            self._cache.invalidate(self.layer_idx, e)
        self._gate_up_overlays.clear()
        self._down_overlays.clear()

    def _gather_unique_experts(
        self,
        uniq_ids: list[int],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if device != self.target_device:
            self.sync_device_and_dtype(device=device)

        u = len(uniq_ids)
        gu_slots: list[torch.Tensor | None] = [None] * u
        dn_slots: list[torch.Tensor | None] = [None] * u
        miss_positions: list[int] = []
        miss_ids: list[int] = []

        for pos, e in enumerate(uniq_ids):
            ov_gu = self._gate_up_overlays.get(e)
            ov_dn = self._down_overlays.get(e)
            if ov_gu is not None and ov_dn is not None:
                gu_slots[pos] = ov_gu
                dn_slots[pos] = ov_dn
                continue
            cached = self._cache.get(self.layer_idx, e)
            if cached is not None:
                gu_slots[pos] = ov_gu if ov_gu is not None else cached[0]
                dn_slots[pos] = ov_dn if ov_dn is not None else cached[1]
                continue
            miss_positions.append(pos)
            miss_ids.append(e)

        if miss_ids:
            multi_miss = len(miss_ids) > 1
            deq_gu = self._dequantize_proj_batch(miss_ids, is_down=False, device=device)
            deq_dn = self._dequantize_proj_batch(miss_ids, is_down=True, device=device)
            for m_idx, (pos, e) in enumerate(zip(miss_positions, miss_ids)):
                gu_e = deq_gu[m_idx].clone() if multi_miss else deq_gu.squeeze(0).clone()
                dn_e = deq_dn[m_idx].clone() if multi_miss else deq_dn.squeeze(0).clone()
                if e not in self._gate_up_overlays and e not in self._down_overlays:
                    self._cache.put(self.layer_idx, e, gu_e, dn_e)
                gu_slots[pos] = self._gate_up_overlays.get(e, gu_e)
                dn_slots[pos] = self._down_overlays.get(e, dn_e)
            del deq_gu, deq_dn

        uniq_gu = torch.stack([t for t in gu_slots if t is not None], dim=0).contiguous()
        uniq_dn = torch.stack([t for t in dn_slots if t is not None], dim=0).contiguous()
        return uniq_gu, uniq_dn

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        from .inkling_loop_pass import inkling_experts_bmm_forward, inkling_experts_grouped_mm_forward

        orig_shape = hidden_states.shape
        d_model = int(orig_shape[-1])
        x_2d = hidden_states.reshape(-1, d_model)
        n_tokens = int(x_2d.shape[0])
        top_k = int(top_k_index.shape[-1]) if top_k_index.ndim >= 2 else int(top_k_index.numel())
        if n_tokens == 0 or top_k == 0:
            return torch.zeros_like(hidden_states)

        dev = hidden_states.device
        flat_idx = top_k_index.reshape(-1).long()
        valid = (flat_idx >= 0) & (flat_idx < self.num_experts)
        safe_idx = flat_idx.clamp(0, self.num_experts - 1)

        uniq_ids_t, inv_flat = torch.unique(safe_idx, sorted=True, return_inverse=True)
        uniq_list = [int(x) for x in uniq_ids_t.tolist()]
        uniq_gu, uniq_dn = self._gather_unique_experts(uniq_list, dev)

        inv_2d = torch.where(valid, inv_flat, torch.full_like(inv_flat, -1)).reshape(n_tokens, top_k)
        view = _CompactActiveExpertsView(
            num_experts=len(uniq_list),
            gate_up_proj=uniq_gu,
            down_proj=uniq_dn,
            _apply_gate=self._apply_gate,
        )

        w_dtype = uniq_gu.dtype
        aligned_16 = (
            uniq_gu.data_ptr() % 16 == 0
            and uniq_dn.data_ptr() % 16 == 0
            and (int(uniq_gu.shape[-1]) * uniq_gu.element_size()) % 16 == 0
            and (int(uniq_dn.shape[-1]) * uniq_dn.element_size()) % 16 == 0
        )
        use_grouped_mm = False
        if hasattr(torch, "_grouped_mm") and aligned_16:
            if dev.type == "cuda":
                use_grouped_mm = w_dtype in (torch.bfloat16, torch.float16) and _cuda_sm_major_for_dev(dev) >= 8
            else:
                use_grouped_mm = w_dtype in (torch.bfloat16, torch.float32)

        if use_grouped_mm:
            return inkling_experts_grouped_mm_forward(view, x_2d, inv_2d, top_k_weights.reshape(n_tokens, top_k)).reshape(
                orig_shape
            )

        if n_tokens <= _BMM_TOKEN_CHUNK:
            return inkling_experts_bmm_forward(view, x_2d, inv_2d, top_k_weights.reshape(n_tokens, top_k)).reshape(
                orig_shape
            )

        w_2d = top_k_weights.reshape(n_tokens, top_k)
        chunks: list[torch.Tensor] = []
        for t0 in range(0, n_tokens, _BMM_TOKEN_CHUNK):
            t1 = min(n_tokens, t0 + _BMM_TOKEN_CHUNK)
            chunks.append(inkling_experts_bmm_forward(view, x_2d[t0:t1], inv_2d[t0:t1], w_2d[t0:t1]))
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

        def _filtered_convert_and_load(
            model: Any,
            state_dict: dict[str, Any],
            load_config: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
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
                expected_missing: set[str] = set()
                for l_idx in present_layers:
                    for pfx in ("model.layers", "model.language_model.layers", "layers"):
                        expected_missing.add(f"{pfx}.{l_idx}.mlp.experts.gate_up_proj")
                        expected_missing.add(f"{pfx}.{l_idx}.mlp.experts.down_proj")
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
    model: nn.Module,
    checkpoint_dir: Path | str,
    *,
    device: str | torch.device,
    dtype: torch.dtype | None = None,
    cache_mb_override: float | None = None,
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
        raise KeyError(
            f"Safetensors checkpoint {checkpoint_dir!s} missing expert shards for layer(s): {missing}"
        )

    dev = torch.device(device)
    if dtype is None:
        embed_w = getattr(getattr(text_model, "embed_tokens", None), "weight", None)
        eff_dtype = embed_w.dtype if isinstance(embed_w, torch.Tensor) else torch.bfloat16
    else:
        eff_dtype = dtype

    shard_pool = MmapShardHandlePool()
    lru_cache = LazyExpertLruCache(
        resolve_lazy_expert_cache_bytes(dev, cache_mb_override=cache_mb_override)
    )

    for layer_idx, layer in enumerate(layers):
        orig_exp = layer.mlp.experts
        lazy_exp = MmapLazyCompressedExperts(
            layer_idx=layer_idx,
            orig_experts=orig_exp,
            layer_fields=by_layer[layer_idx],
            shard_pool=shard_pool,
            lru_cache=lru_cache,
            target_device=dev,
            target_dtype=eff_dtype,
        )
        layer.mlp.experts = lazy_exp

    text_model._portia_lazy_shard_pool = shard_pool  # type: ignore[attr-defined]
    text_model._portia_lazy_lru_cache = lru_cache  # type: ignore[attr-defined]
    if model is not text_model:
        try:
            model._portia_lazy_shard_pool = shard_pool  # type: ignore[attr-defined]
            model._portia_lazy_lru_cache = lru_cache  # type: ignore[attr-defined]
        except Exception:
            pass
    return shard_pool, lru_cache
